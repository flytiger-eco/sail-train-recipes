"""Offline unit tests for tools/numa_bind/numa_bind.sh across CPU topologies."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NUMA_BIND = ROOT / "tools/numa_bind/numa_bind.sh"
VERIFY_BIND = ROOT / "tools/numa_bind/verify_numa_bind.sh"


def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _write_fake_smi(bin_dir: Path, name: str, query_lines: list[str], topo_text: str = "") -> Path:
    smi = bin_dir / name
    q_body = "\n".join(query_lines)
    smi.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "topo" ]]; then\n'
        "  cat <<'TOPO'\n"
        f"{topo_text}\n"
        "TOPO\n"
        "  exit 0\n"
        "fi\n"
        "cat <<'CSV'\n"
        f"{q_body}\n"
        "CSV\n"
    )
    smi.chmod(0o755)
    return smi


def _populate_cpu_sysfs(
    sysfs: Path,
    phys_count: int,
    smt_stride: int,
    l3_groups: list[list[int]],
    node_distances: dict[int, list[int]],
    pci_devices: list[tuple[str, int, str]],
) -> None:
    cpu_to_l3: dict[int, str] = {}
    for grp in l3_groups:
        all_in_grp = sorted(grp + ([c + smt_stride for c in grp] if smt_stride else []))
        lo, hi = grp[0], grp[-1]
        if smt_stride:
            s_lo, s_hi = lo + smt_stride, hi + smt_stride
            s_str = f"{lo}-{hi},{s_lo}-{s_hi}" if lo != hi else f"{lo},{s_lo}"
        else:
            s_str = f"{lo}-{hi}" if lo != hi else str(lo)
        for c in all_in_grp:
            cpu_to_l3[c] = s_str

    for p in range(phys_count):
        sibs = [p, p + smt_stride] if smt_stride else [p]
        sib_str = ",".join(str(x) for x in sibs)
        for c in sibs:
            tdir = sysfs / f"devices/system/cpu/cpu{c}/topology"
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "thread_siblings_list").write_text(sib_str + "\n")
            cdir = sysfs / f"devices/system/cpu/cpu{c}/cache/index3"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "level").write_text("3\n")
            (cdir / "shared_cpu_list").write_text(cpu_to_l3[c] + "\n")

    total_logical = phys_count * (2 if smt_stride else 1)
    (sysfs / "devices/system/cpu/online").write_text(f"0-{total_logical - 1}\n")

    ndir = sysfs / "devices/system/node"
    ndir.mkdir(parents=True, exist_ok=True)
    nodes = sorted(node_distances)
    (ndir / "online").write_text(f"{nodes[0]}-{nodes[-1]}\n" if len(nodes) > 1 else f"{nodes[0]}\n")
    for nid, dists in node_distances.items():
        d = ndir / f"node{nid}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "distance").write_text(" ".join(str(x) for x in dists) + "\n")

    for bdf, numa, local_cpus in pci_devices:
        pdir = sysfs / "bus/pci/devices" / bdf
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "numa_node").write_text(f"{numa}\n")
        (pdir / "local_cpulist").write_text(f"{local_cpus}\n")


def _parse_plan_lines(stdout: str) -> dict[int, dict[str, str]]:
    plans = {}
    for ln in stdout.splitlines():
        if ln.startswith("rank="):
            kv = dict(re.findall(r"(\w+)=([^\s]+)", ln))
            plans[int(kv["rank"])] = kv
    return plans


class NumaBindTests(unittest.TestCase):
    def _run(self, args: list[str], extra_env: dict[str, str]) -> subprocess.CompletedProcess:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
        }
        env.update(extra_env)
        return subprocess.run(
            ["bash", str(NUMA_BIND), *args],
            env=env,
            capture_output=True,
            text=True,
        )

    def _build_amd_epyc_fixture(self, tmp: Path) -> dict[str, str]:
        """Dual-socket AMD EPYC 128p/256l, 16 CCDs (8p/CCD), 2 NUMA, 8x PPU."""
        sysfs = tmp / "sys"
        l3_groups = [list(range(i, i + 8)) for i in range(0, 128, 8)]
        pci = [
            ("0001:03:00.0", 1, "64-127,192-255"),
            ("0001:5d:00.0", 1, "64-127,192-255"),
            ("0001:1b:00.0", 1, "64-127,192-255"),
            ("0001:87:00.0", 1, "64-127,192-255"),
            ("0000:95:00.0", 0, "0-63,128-191"),
            ("0000:ef:00.0", 0, "0-63,128-191"),
            ("0000:6b:00.0", 0, "0-63,128-191"),
            ("0000:d7:00.0", 0, "0-63,128-191"),
        ]
        _populate_cpu_sysfs(
            sysfs,
            phys_count=128,
            smt_stride=128,
            l3_groups=l3_groups,
            node_distances={0: [10, 32], 1: [32, 10]},
            pci_devices=pci,
        )
        proc_status = tmp / "status"
        proc_status.write_text("Cpus_allowed_list:\t0-255\nMems_allowed_list:\t0-1\n")
        smi = _write_fake_smi(
            tmp,
            "ppu-smi",
            [f"{i}, 0000{bdf}, PPU-UUID-{i}" for i, (bdf, _, _) in enumerate(pci)],
        )
        return {
            "_NUMA_BIND_SYSFS_ROOT": str(sysfs),
            "_NUMA_BIND_PROC_STATUS": str(proc_status),
            "NUMA_SMI_BIN": str(smi),
        }

    def test_shell_syntax(self):
        for script in (NUMA_BIND, VERIFY_BIND):
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"{script.name}: {res.stderr}")

    def test_amd_epyc_default_8_ranks(self):
        with tempfile.TemporaryDirectory() as td:
            env = self._build_amd_epyc_fixture(Path(td))
            res = self._run(["--plan"], env)
            self.assertEqual(res.returncode, 0, res.stderr)
            plans = _parse_plan_lines(res.stdout)
            self.assertEqual(len(plans), 8)
            expected = {
                0: ("64-79,192-207", "bind:1", "16"),
                1: ("80-95,208-223", "bind:1", "16"),
                2: ("96-111,224-239", "bind:1", "16"),
                3: ("112-127,240-255", "bind:1", "16"),
                4: ("0-15,128-143", "bind:0", "16"),
                5: ("16-31,144-159", "bind:0", "16"),
                6: ("32-47,160-175", "bind:0", "16"),
                7: ("48-63,176-191", "bind:0", "16"),
            }
            all_cpus: set[int] = set()
            for r, (cpus, mem, omp) in expected.items():
                self.assertEqual(plans[r]["cpus"], cpus)
                self.assertEqual(plans[r]["mem"], mem)
                self.assertEqual(plans[r]["omp"], omp)
                self.assertEqual(plans[r]["l3_domains"], "2/8")
                cset = _parse_cpulist(cpus)
                self.assertFalse(all_cpus & cset)
                all_cpus |= cset
            self.assertEqual(len(all_cpus), 256)

    def test_reordered_and_uuid_visible_devices(self):
        with tempfile.TemporaryDirectory() as td:
            env = self._build_amd_epyc_fixture(Path(td))
            res = self._run(["--plan"], {**env, "CUDA_VISIBLE_DEVICES": "4,5,6,7,0,1,2,3"})
            self.assertEqual(res.returncode, 0, res.stderr)
            plans = _parse_plan_lines(res.stdout)
            self.assertEqual(plans[0]["dev"], "PPU4")
            self.assertEqual(plans[0]["cpus"], "0-15,128-143")
            self.assertEqual(plans[0]["mem"], "bind:0")
            self.assertEqual(plans[4]["dev"], "PPU0")
            self.assertEqual(plans[4]["cpus"], "64-79,192-207")
            self.assertEqual(plans[4]["mem"], "bind:1")

            res_uuid = self._run(["--plan"], {**env, "CUDA_VISIBLE_DEVICES": "PPU-UUID-0,PPU-UUID-2,PPU-UUID-4,PPU-UUID-6"})
            self.assertEqual(res_uuid.returncode, 0, res_uuid.stderr)
            p4 = _parse_plan_lines(res_uuid.stdout)
            self.assertEqual(len(p4), 4)
            self.assertEqual(p4[0]["omp"], "32")
            self.assertEqual(p4[0]["l3_domains"], "4/8")

    def test_smt_off_and_reserve_cores_and_cgroup_quota(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = self._build_amd_epyc_fixture(tmp)

            # SMT off
            res = self._run(["--plan"], {**env, "NUMA_SMT": "0"})
            self.assertEqual(res.returncode, 0, res.stderr)
            p = _parse_plan_lines(res.stdout)
            self.assertEqual(p[0]["cpus"], "64-79")
            self.assertEqual(p[0]["logical"], "16")
            self.assertEqual(p[0]["omp"], "16")

            # Reserve 2 physical cores per NUMA (64 -> 62 usable -> 15/rank)
            res_r = self._run(["--plan"], {**env, "NUMA_RESERVE_CORES": "2"})
            self.assertEqual(res_r.returncode, 0, res_r.stderr)
            pr = _parse_plan_lines(res_r.stdout)
            self.assertEqual(pr[0]["phys"], "15")
            self.assertNotIn(64, _parse_cpulist(pr[0]["cpus"]))
            self.assertNotIn(0, _parse_cpulist(pr[4]["cpus"]))

            # Cgroup restriction (32 phys cores on NUMA 1 across 4 ranks -> 8 phys/rank)
            (tmp / "status").write_text("Cpus_allowed_list:\t64-95,192-223\nMems_allowed_list:\t1\n")
            res_cg = self._run(["--plan"], {**env, "CUDA_VISIBLE_DEVICES": "0,1,2,3"})
            self.assertEqual(res_cg.returncode, 0, res_cg.stderr)
            pcg = _parse_plan_lines(res_cg.stdout)
            self.assertEqual(len(pcg), 4)
            self.assertEqual(pcg[0]["cpus"], "64-71,192-199")
            self.assertEqual(pcg[0]["omp"], "8")

    def test_intel_xeon_flat_llc_2_socket(self):
        """Dual-socket Intel Xeon (96p/192l, 1 shared LLC per socket, 8x PPU)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sysfs = tmp / "sys"
            l3_groups = [list(range(0, 48)), list(range(48, 96))]
            pci = [
                (f"0000:1{i}:00.0", 0, "0-47,96-143") for i in range(4)
            ] + [
                (f"0000:8{i}:00.0", 1, "48-95,144-191") for i in range(4)
            ]
            _populate_cpu_sysfs(
                sysfs,
                phys_count=96,
                smt_stride=96,
                l3_groups=l3_groups,
                node_distances={0: [10, 21], 1: [21, 10]},
                pci_devices=pci,
            )
            ps = tmp / "status"
            ps.write_text("Cpus_allowed_list:\t0-191\nMems_allowed_list:\t0-1\n")
            smi = _write_fake_smi(tmp, "ppu-smi", [f"{i}, 0000{b}, U-{i}" for i, (b, _, _) in enumerate(pci)])
            res = self._run(
                ["--plan"],
                {"_NUMA_BIND_SYSFS_ROOT": str(sysfs), "_NUMA_BIND_PROC_STATUS": str(ps), "NUMA_SMI_BIN": str(smi)},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            plans = _parse_plan_lines(res.stdout)
            self.assertEqual(plans[0]["cpus"], "0-11,96-107")
            self.assertEqual(plans[0]["omp"], "12")
            self.assertEqual(plans[0]["mem"], "bind:0")
            self.assertEqual(plans[4]["cpus"], "48-59,144-155")
            self.assertEqual(plans[4]["mem"], "bind:1")

    def test_hygon_8_numa_ccx_and_mem_policies(self):
        """Dual-socket Hygon 8-NUMA (4 dies/socket, 4p/CCX, dist 10/16/32, 8x PPU)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sysfs = tmp / "sys"
            l3_groups = [list(range(i, i + 4)) for i in range(0, 64, 4)]
            dists = {}
            for n in range(8):
                sock = n // 4
                dists[n] = [10 if m == n else (16 if m // 4 == sock else 32) for m in range(8)]
            pci = [(f"0000:{n+1:02x}:00.0", n, f"{n*8}-{n*8+7},{64+n*8}-{64+n*8+7}") for n in range(8)]
            _populate_cpu_sysfs(
                sysfs,
                phys_count=64,
                smt_stride=64,
                l3_groups=l3_groups,
                node_distances=dists,
                pci_devices=pci,
            )
            ps = tmp / "status"
            ps.write_text("Cpus_allowed_list:\t0-127\nMems_allowed_list:\t0-7\n")
            smi = _write_fake_smi(tmp, "ppu-smi", [f"{i}, 0000{b}, H-{i}" for i, (b, _, _) in enumerate(pci)])
            base_env = {
                "_NUMA_BIND_SYSFS_ROOT": str(sysfs),
                "_NUMA_BIND_PROC_STATUS": str(ps),
                "NUMA_SMI_BIN": str(smi),
            }

            # local-socket groups dies 0-3 and 4-7
            res = self._run(["--plan"], {**base_env, "NUMA_MEM_POLICY": "local-socket"})
            self.assertEqual(res.returncode, 0, res.stderr)
            plans = _parse_plan_lines(res.stdout)
            self.assertEqual(plans[0]["cpus"], "0-7,64-71")
            self.assertEqual(plans[0]["mem"], "bind:0-3")
            self.assertEqual(plans[5]["mem"], "bind:4-7")
            self.assertEqual(plans[0]["l3_domains"], "2/2")

            # preferred policy
            res_pref = self._run(
                ["--dry-run", "--", "python3", "train.py"],
                {**base_env, "SLURM_LOCALID": "3", "NUMA_MEM_POLICY": "preferred"},
            )
            self.assertEqual(res_pref.returncode, 0, res_pref.stderr)
            self.assertIn("--preferred=3", res_pref.stdout)
            self.assertIn("OMP_NUM_THREADS=8", res_pref.stdout)

            # none policy
            res_none = self._run(
                ["--dry-run", "--", "python3", "train.py"],
                {**base_env, "OMPI_COMM_WORLD_LOCAL_RANK": "2", "NUMA_MEM_POLICY": "none"},
            )
            self.assertEqual(res_none.returncode, 0, res_none.stderr)
            self.assertNotIn("--membind", res_none.stdout)
            self.assertNotIn("--preferred", res_none.stdout)
            self.assertIn("--physcpubind=16-23,80-87", res_none.stdout)

    def test_nvidia_fallback_and_omp_keep_and_disable_passthrough(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = self._build_amd_epyc_fixture(tmp)
            # Replace with nvidia-smi stub + topo fallback (set pci numa_node=-1)
            for p in (tmp / "sys/bus/pci/devices").glob("*/numa_node"):
                p.write_text("-1\n")
            topo = (
                "\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\n"
                "GPU0\tX\tNV8\t64-127,192-255\t1\n"
                "GPU1\tNV8\tX\t0-63,128-191\t0\n"
            )
            nv = _write_fake_smi(
                tmp,
                "nvidia-smi",
                ["0, 00000001:03:00.0, GPU-0", "1, 00000000:95:00.0, GPU-1"],
                topo_text=topo,
            )
            nv_env = {**env, "NUMA_SMI_BIN": str(nv)}
            res = self._run(
                ["--dry-run", "--rank", "0", "--", "python3", "-u", "train.py"],
                {**nv_env, "NUMA_OMP_THREADS": "keep", "OMP_NUM_THREADS": "4"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("OMP_NUM_THREADS=", res.stdout)
            self.assertIn("--membind=1", res.stdout)

            # Disable passthrough
            res_dis = self._run(
                ["--dry-run", "--", "python3", "train.py", "--foo"],
                {**nv_env, "NUMA_BIND_DISABLE": "1"},
            )
            self.assertEqual(res_dis.returncode, 0, res_dis.stderr)
            self.assertEqual(res_dis.stdout.strip(), "exec python3 train.py --foo")

    def test_ppu_smi_space_padded_topo_fallback_with_nics(self):
        """Fallback to real ppu-smi topo -m format (space-padded with NIC & PPU NUMA ID columns)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = self._build_amd_epyc_fixture(tmp)
            for p in (tmp / "sys/bus/pci/devices").glob("*/numa_node"):
                p.write_text("-1\n")
            for p in (tmp / "sys/bus/pci/devices").glob("*/local_cpulist"):
                p.unlink()
            topo = (
                "         PPU0    PPU1    NIC0    NIC1    CPU Affinity    NUMA Affinity   PPU NUMA ID \n"
                " PPU0    X       SYS     SYS     PIX     64-127,192-255  1               1           \n"
                " PPU1    SYS     X       PIX     SYS     0-63,128-191    0               0           \n"
                " NIC0    SYS     PIX     X       SYS     0-63,128-191    0                           \n"
                " NIC1    PIX     SYS     SYS     X       64-127,192-255  1                           \n"
            )
            smi = _write_fake_smi(
                tmp,
                "ppu-smi",
                ["0, 00000001:03:00.0, PPU-0", "1, 00000000:95:00.0, PPU-1"],
                topo_text=topo,
            )
            res = self._run(["--plan"], {**env, "NUMA_SMI_BIN": str(smi)})
            self.assertEqual(res.returncode, 0, res.stderr)
            plans = _parse_plan_lines(res.stdout)
            self.assertEqual(len(plans), 2)
            self.assertEqual(plans[0]["cpus"], "64-127,192-255")
            self.assertEqual(plans[0]["mem"], "bind:1")
            self.assertEqual(plans[1]["cpus"], "0-63,128-191")
            self.assertEqual(plans[1]["mem"], "bind:0")


if __name__ == "__main__":
    unittest.main()
