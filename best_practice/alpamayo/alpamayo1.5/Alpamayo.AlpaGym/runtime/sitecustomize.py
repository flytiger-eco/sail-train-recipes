"""Load the optional vision and decode optimizations as Qwen3-VL is imported."""
import os
import sys

_COMBO = os.environ.get("A15_VISION_COMBO") == "1"
_DECODE = os.environ.get("A15_DECODE_FUSION") == "1"

if _COMBO or _DECODE:
    import importlib.abc

    _TARGET = "transformers.models.qwen3_vl.modeling_qwen3_vl"

    class _A15VisionComboImportHook(importlib.abc.MetaPathFinder):
        _armed = True

        def find_spec(self, fullname, path=None, target=None):
            if fullname != _TARGET or not self._armed:
                return None
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find = getattr(finder, "find_spec", None)
                if find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return None
            self._armed = False
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                if _COMBO:
                    from alpagym_a15_sde.vision_combo_compat import apply_vision_combo

                    if not apply_vision_combo():
                        raise RuntimeError(
                            "A15_VISION_COMBO=1 但 vision combo 安装失败（指纹不匹配？）"
                        )
                    print("[A15SDE][vision-combo] installed via sitecustomize import hook",
                          flush=True)
                if _DECODE:
                    from alpagym_a15_sde.decode_fusion_compat import apply_decode_fusion

                    if not apply_decode_fusion():
                        raise RuntimeError(
                            "A15_DECODE_FUSION=1 但 decode fusion 安装失败（指纹不匹配？）"
                        )
                    print("[A15SDE][decode-fusion] installed via sitecustomize import hook",
                          flush=True)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _A15VisionComboImportHook())
