# Compatibility workaround; see the recipe change table.
# Compatibility workaround; see the recipe change table.
# Compatibility workaround; see the recipe change table.
# Compatibility workaround; see the recipe change table.
# Compatibility workaround; see the recipe change table.
# Compatibility workaround; see the recipe change table.
# Compatibility workaround; see the recipe change table.
import sys
import types


class TensorDict(dict):
    """Minimal dict-backed stand-in for tensordict.TensorDict (dict-only usage)."""

    def __init__(self, source=None, **kwargs):
        super().__init__()
        if source is not None:
            self.update(source)
        if kwargs:
            self.update(kwargs)


_mod = types.ModuleType("tensordict")
_mod.TensorDict = TensorDict
_mod.__doc__ = "PPU shim: dict-backed TensorDict (see ppu_tensordict_shim.py)"
sys.modules["tensordict"] = _mod
print("[PPU-TENSORDICT-SHIM] dict-backed TensorDict registered", flush=True)