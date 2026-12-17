# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import ModuleType
from unittest.mock import Mock

from vllm_ascend.models.deepseek_v41.cannbot_warmup import QLI_PROFILES, _warm_variants


def test_compiles_serving_provider_variants(monkeypatch):
    def provider(name, entry):
        module = ModuleType("ops." + name)
        exec("def compute(): pass", module.__dict__)
        cache = Mock()
        setattr(module, entry, cache)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        return module.compute, cache

    mla, mla_cache = provider("mla", "_get_compiled_variant")
    sparse, sparse_cache = provider("sparse", "_get_compiled_fused_runner")
    qli, qli_cache = provider("qli", "_get_compiled_fused_runner")
    _warm_variants(None, mla, sparse, qli)
    assert [c.args for c in mla_cache.call_args_list] == [
        (compressed, True, compressed, False, mode) for compressed in (False, True) for mode in ("local32", "pipe32")
    ]
    sparse_cache.assert_called_once_with(16384, 512, 2048, 3, 1, True, True, True, True, False, 128, 8)
    assert [c.args for c in qli_cache.call_args_list] == list(QLI_PROFILES)
