"""Prepare an experimental read-only overlay for the pinned motion loader."""

import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "915ec67b063466a25fcf8cc32731dcd77075d85b4aeec5a2a8879c7221fcc349"
INIT = "    self.motion_names: list[str] = names\n"
LOOKUP = "    return self.fk(\n      self.root_pos_w[frames],"
BUILD = """
    self._reference_states = None
    # Only immutable short clips are eligible. Leave predicted states differentiable.
    n = self.time_step_total
    if 0 < n <= 4096 and not any(x.requires_grad for x in (
      self.root_pos_w, self.root_quat_w, self.joint_pos,
      self.root_lin_vel_w, self.root_ang_vel_w, self.joint_vel,
    )):
      with torch.no_grad():
        ids = torch.arange(n, device=self.joint_pos.device)
        packed = torch.cat(self.body_state(ids), dim=-1)
        # Exercise all frames, repeated indices and both training batch sizes.
        for size in (64, 4096):
          batch = torch.arange(size, device=ids.device) % n
          if not torch.equal(packed[batch], torch.cat(self.body_state(batch), dim=-1)):
            raise RuntimeError("Reference kinematics failed the exact comparison")
        self._reference_states = packed
        print(f"Reference cache verified for {n} frames, {packed.numel() * packed.element_size()} bytes")
"""
READ = """    if self._reference_states is not None:
      return self._reference_states[frames].split((3, 4, 3, 3), dim=-1)
"""


def prepare(source, output):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected commands.py from the pinned mjlab_research checkout")
    text = raw.decode("utf-8")
    if text.count(INIT) != 1 or text.count(LOOKUP) != 1:
        raise ValueError("Unexpected motion loader layout")
    updated = text.replace(INIT, INIT + BUILD).replace(LOOKUP, READ + LOOKUP)
    compile(updated, str(output), "exec")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
