"""Keep optional visualization modules out of the headless AlpaSim driver."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import types

BLOCKED_ROOTS = ("alpamayo1_5", "alpamayo_r1", "alpamayo2_super", "vam")
GEN = "/opt/alpagym/sources/runtime/alpasim_gen"


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED_ROOTS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass
