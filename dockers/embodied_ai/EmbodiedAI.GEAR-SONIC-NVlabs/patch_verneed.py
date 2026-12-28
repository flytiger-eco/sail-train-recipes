#!/usr/bin/env python3
"""patch_verneed.py: retarget local wheel CUDA ELF dependencies for the PPU SDK."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

# Compatibility workaround; see the recipe change table.
RETARGETED = [
    "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13",
    "libnvjpeg.so.13", "libcufft.so.12", "libnvrtc.so.13", "libcupti.so.13", "libcusolver.so.12",
]


def elf_hash(name: bytes) -> int:
    h = 0
    for c in name:
        h = ((h << 4) + c) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xFFFFFFFF
    return h & 0xFFFFFFFF


def sections(data: bytes):
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01":
        raise RuntimeError("Only ELF64 little-endian libraries are supported")
    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    if e_shnum == 0 or e_shentsize < 64 or e_shoff + e_shentsize * e_shnum > len(data):
        raise RuntimeError("Unsupported or truncated ELF section table")
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off)
        if sh_type != 8 and sh_offset + sh_size > len(data):
            raise RuntimeError("Truncated ELF section")
        yield i, sh_name, sh_type, sh_offset, sh_size


def patch(path: Path):
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Refusing symlink or non-file library targets")
    original = path.read_bytes()
    data = bytearray(original)
    dynstr = verneed = None
    for i, sh_name, sh_type, sh_offset, sh_size in sections(data):
        # SHT_STRTAB=3 with index from e_shstrndx; find .gnu.version_r by type
        if sh_type == 0x6FFFFFFE:  # SHT_GNU_verneed
            verneed = (sh_offset, sh_size)
    if verneed is None:
        return None
    # Compatibility workaround; see the recipe change table.
    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    for i, sh_name, sh_type, sh_offset, sh_size in sections(data):
        if sh_type == 0x6FFFFFFE:
            sh_link, = struct.unpack_from("<I", data, e_shoff + i * e_shentsize + 0x28)
            if sh_link >= e_shnum:
                raise RuntimeError("Invalid version-string table link")
            lnk_off = e_shoff + sh_link * e_shentsize
            _, _, _, _, lnk_data_off, lnk_size = struct.unpack_from("<IIQQQQ", data, lnk_off)
            dynstr = (lnk_data_off, lnk_size)
    if dynstr is None:
        return None
    strtab_off, strtab_size = dynstr
    if strtab_off + strtab_size > len(data):
        raise RuntimeError("Truncated version-string table")
    patched = {}
    off, size = verneed
    end = off + size
    while off < end:
        if off + 16 > end:
            raise RuntimeError("Truncated version requirement")
        vn_version, vn_cnt, vn_file, vn_aux, vn_next = struct.unpack_from("<HHIII", data, off)
        if vn_version != 1 or (vn_cnt and vn_aux < 16):
            raise RuntimeError("Invalid version requirement")
        aux = off + vn_aux
        for ordinal in range(vn_cnt):
            if aux < off + 16 or aux + 16 > end:
                raise RuntimeError("Invalid version auxiliary entry")
            vna_hash, vna_flags, vna_other, vna_name, vna_next = struct.unpack_from(
                "<IHHII", data, aux)
            if vna_name >= strtab_size:
                raise RuntimeError("Invalid version-string offset")
            name_end = data.index(b"\0", strtab_off + vna_name, strtab_off + strtab_size)
            s = bytes(data[strtab_off + vna_name:name_end]).decode()
            if s in RETARGETED:
                new_hash = elf_hash(s.encode())
                if new_hash != vna_hash:
                    patched[s] = (vna_hash, new_hash)
                    struct.pack_into("<I", data, aux, new_hash)
            if ordinal < vn_cnt - 1 and vna_next < 16:
                raise RuntimeError("Invalid version auxiliary chain")
            aux += vna_next
        if vn_next == 0:
            break
        if vn_next < 16 or off + vn_next >= end:
            raise RuntimeError("Invalid version requirement chain")
        off += vn_next
    if patched:
        before = hashlib.sha256(original).hexdigest()
        if path.read_bytes() != original:
            raise RuntimeError("Library changed concurrently; refusing to overwrite it")
        path.write_bytes(bytes(data))
        return {"sha256_before": before, "sha256_after": hashlib.sha256(bytes(data)).hexdigest(),
                "hash_updates": {k: list(v) for k, v in patched.items()}}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libdir", type=Path, help="Fresh local wheel library directory")
    parser.add_argument("--output", required=True, type=Path, help="New audit file outside the image drivers")
    args = parser.parse_args()
    if not args.libdir.is_dir() or args.libdir.resolve() != args.libdir.absolute():
        raise RuntimeError("Use an existing real directory, not a symlink path")
    files = sorted(args.libdir.glob("*.so"))
    if not files:
        raise RuntimeError("No .so libraries found; refusing an empty success report")
    report = {}
    with args.output.open("x", encoding="utf-8") as out:
        for path in files:
            result = patch(path)
            if result:
                report[path.name] = result
        json.dump(report, out, indent=2)
        out.write("\n")
    print("report:", args.output)


if __name__ == "__main__":
    main()
