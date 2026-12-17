# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Populate the A5 prefill DSL providers' process-local callable caches."""

import inspect
import logging
from functools import cache
from types import ModuleType

logger = logging.getLogger(__name__)

QLI_PROFILES = (
    (512, True, 2048, 3, 1, True, True, True, True, 128, 8, 32, 6, False, False),
    (512, False, 1, 3, 2, True, True, True, True, 64, 8, 32, 6, False, False),
    (512, False, 1, 3, 2, True, True, True, True, 64, 8, 32, 6, True, False),
)


def _provider(fn, entry):
    """Resolve the implementation also when a vLLM adapter re-exports a callable."""
    fn = inspect.unwrap(fn)
    module = inspect.getmodule(fn)
    if module is not None and callable(vars(module).get(entry)):
        return module
    # Packaged adapters also import the underlying op as a function or a module.
    for name in getattr(getattr(fn, "__code__", None), "co_names", ()):
        obj = fn.__globals__.get(name)
        owner = obj if isinstance(obj, ModuleType) else inspect.getmodule(obj)
        if owner is not None and owner.__name__.startswith("ops.") and callable(vars(owner).get(entry)):
            return owner
    raise RuntimeError(f"CannBotDSL provider for {fn} does not expose {entry}")


@cache
def precompile(device, prologue):
    # Each device/worker warms the same Python modules used by the dispatcher.
    import torch

    from vllm_ascend.ops.packaged_attention import _get_dsl_ops

    with torch.npu.device(device):
        _warm_variants(
            prologue,
            _get_dsl_ops("mixed_quant_sparse_flash_mla")[0],
            _get_dsl_ops("quant_sparse_lightning_indexer")[0],
            _get_dsl_ops("quant_lightning_indexer")[0],
        )
    logger.info("Finished A5 prefill CannBotDSL warmup on %s", device)


def _warm_variants(prologue, mla, qsli, qli):
    if prologue is not None:
        q = _provider(prologue, "_buckets_cached")
        geo = q.Geometry(
            q.FROZEN_DIM, q.FROZEN_Q_LORA, q.FROZEN_N_HEADS, q.FROZEN_D, q.FROZEN_DR, q.resolve_cube_cores(), True
        )
        for plan, _, _ in q._buckets_cached(geo):
            op = q.IndexerPrologueQw(
                plan.t, geo.dim, geo.q_lora, geo.n_heads, geo.d, geo.dr, geo.cube_cores, t_dyn=True, tile_plan=plan
            )
            q._run_for(op, geo)

    compile_mla = _provider(mla, "_get_compiled_variant")._get_compiled_variant
    for compressed in (False, True):
        for mode in ("local32", "pipe32"):
            compile_mla(compressed, True, compressed, False, mode)

    compile_qsli = _provider(qsli, "_get_compiled_fused_runner")._get_compiled_fused_runner
    compile_qsli(16384, 512, 2048, 3, 1, True, True, True, True, False, 128, 8)

    # Current standard QLI dispatches to a native CANN op. Only DSL
    # builds that actually own a callable cache need these three entries.
    owner = inspect.getmodule(inspect.unwrap(qli))
    if owner is not None and callable(vars(owner).get("_get_compiled_fused_runner")):
        for args in QLI_PROFILES:
            owner._get_compiled_fused_runner(*args)
    else:
        logger.info("CannBotDSL warmup: QLI uses the native CANN provider")
