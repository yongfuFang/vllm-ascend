#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Activation pre-quantization for the DP/PCP MoE prepare path.

The all-gather based MoE prepare moves the full activation matrix between
ranks. For W8A8/W4A8 the activation only needs to be int8 by the time the
grouped matmul runs, and the activation quantization is *per token*: each row
is scaled by its own absolute maximum, so quantizing a row before or after a
row-wise all-gather produces the same result. Doing it before the collectives
halves the dominant payload (bf16 -> int8) without changing any value the
experts consume.

This module stays importable with only ``torch`` available so the numerics can
be unit tested on CPU without the NPU runtime.

Pre-quantization is mutually exclusive with two runtime modes:

* ``apply_router_weight_on_input`` makes ``token_dispatch`` scale
  ``hidden_states`` by ``topk_weights``, which is a dtype error once the
  prepare path has turned the activations int8.
* MoE LoRA on a W8A8/W4A8 base requires unquantized activations before expert
  routing (``lora/quant_moe.py`` raises ``NotImplementedError`` otherwise), so
  a LoRA-wrapped layer must keep the bf16 gather. The veto uses the layer
  wiring rather than the per-batch LoRA flag: the latter is local to each
  rank, and DP ranks must agree on the gather payload dtype.

The helpers below expose both signals so the call site and the prepare path
can veto pre-quantization before the wrong tensor reaches dispatch.
"""

import os

import torch

# Default-on: 1 enables pre-quantization when
# the scheme and topology allow it; set 0 to restore the legacy bf16 gather.
PREQUANT_ENV = "VLLM_ASCEND_MOE_PREPARE_PREQUANT"

# Only int8 activation schemes take this path. MX formats use per-block scales
# and non-int8 payloads; W4A16/W8A8FP do not quantize activations the same way.
PREQUANT_QUANT_TYPE_NAMES = frozenset({"W8A8", "W4A8"})

# Padding rows are zero activations, so their int8 payload is zero and
# dequantizes to zero for any finite scale. A zero *scale* would become inf/nan
# in the dequant multiply, so padding rows get the neutral dequant scale 1.0.
SCALE_PAD_VALUE = 1.0

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

# ``FusedMoE`` stores the flag on the layer; ``FusedMoEConfig`` is checked as a
# forward-compatible secondary source in case upstream ever moves it there.
ROUTER_WEIGHT_ON_INPUT_ATTR = "apply_router_weight_on_input"

# ``token_dispatch`` may only scale unquantized activations by the router
# weights. Everything else (int8, fp8, uint8-packed fp4) is a hard error.
ROUTER_WEIGHT_INPUT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def quant_type_name(quant_type) -> str:
    """Return the enum member name (``W4A8``) for a QuantType-like value."""
    return str(getattr(quant_type, "name", quant_type))


def prequant_requested(env: str | None = None) -> bool:
    """Whether the kill switch env flag asks for pre-quantization."""
    if env is None:
        env = os.environ.get(PREQUANT_ENV, "1")
    return str(env).strip().lower() in _TRUE_VALUES


def prequant_applicable(quant_type, dp_size: int, pcp_size: int, env: str | None = None) -> bool:
    """Whether the env switch, scheme and topology allow pre-quantization.

    This ignores runtime vetoes such as LoRA or
    ``apply_router_weight_on_input``; callers use it to tell "the guard
    blocked a would-be pre-quantization" apart from "the path never
    pre-quantizes anyway" when deciding whether to warn.
    """
    if not prequant_requested(env):
        return False
    if quant_type_name(quant_type) not in PREQUANT_QUANT_TYPE_NAMES:
        return False
    return int(dp_size or 1) > 1 or int(pcp_size or 1) > 1


def should_prequant(
    quant_type,
    dp_size: int,
    pcp_size: int,
    env: str | None = None,
    allow_prequant: bool = True,
    lora_active: bool = False,
) -> bool:
    """Decide whether ``prepare`` may quantize before its collectives.

    Falls back to the bf16 gather when the flag is off, the activation scheme
    is not int8, there is no collective to shrink (DP = PCP = 1), the caller
    vetoed pre-quantization (``allow_prequant=False``), or the layer is
    LoRA-wrapped (``lora_active``): the W8A8/W4A8 quantized-LoRA path requires
    unquantized activations before expert routing. ``lora_active`` describes
    the layer wiring, which is identical on every rank, because a per-batch
    flag can differ across DP ranks and the gather payload dtype must agree.
    In the single-rank case the downstream grouped matmul quantizes the same
    tensor anyway, so pre-quantizing would only add a copy.
    """
    if not allow_prequant or lora_active:
        return False
    return prequant_applicable(quant_type, dp_size, pcp_size, env)


def router_weight_on_input(source) -> bool | None:
    """Read ``apply_router_weight_on_input`` from a layer or MoE config.

    Checks ``source`` first (the ``FusedMoE`` layer owns the flag) and then a
    nested ``source.moe_config``. Returns ``None`` when neither owner carries
    the attribute, so the caller can pick the conservative direction itself.
    """
    if source is None:
        return None
    for owner in (source, getattr(source, "moe_config", None)):
        if owner is None:
            continue
        value = getattr(owner, ROUTER_WEIGHT_ON_INPUT_ATTR, None)
        if value is not None:
            return bool(value)
    return None


def prequant_allowed_by_source(source, *, unknown: bool) -> bool:
    """Whether ``source``'s router-weight mode permits pre-quantization.

    ``apply_router_weight_on_input=True`` makes ``token_dispatch`` scale the
    activations by the router weights, which is invalid once they are int8.

    ``unknown`` decides what to do when the source does not carry the flag:
    the authoritative call site passes ``False`` (refuse to pre-quantize), a
    config that simply has no such field passes ``True`` and leaves the
    decision to the caller.
    """
    flag = router_weight_on_input(source)
    if flag is None:
        return unknown
    return not flag


def require_router_weight_input_dtype(dtype: torch.dtype) -> None:
    """Fail fast before ``token_dispatch`` scales activations by topk_weights.

    When ``apply_router_weight_on_input`` is set the dispatcher computes
    ``hidden_states * topk_weights``. That is only meaningful for unquantized
    floating activations: int8 activations (COMM-6 pre-quantized, EP prepare
    for W8A8) or fp8/fp4 payloads would be silently wrong, so raise instead of
    producing garbage.
    """
    if dtype not in ROUTER_WEIGHT_INPUT_DTYPES:
        raise RuntimeError(
            "apply_router_weight_on_input is incompatible with quantized "
            f"hidden_states (dtype={dtype}); disable prepare pre-quantization "
            "or apply_router_weight_on_input"
        )


def pad_rows(tensor: torch.Tensor, target_rows: int, value=0) -> torch.Tensor:
    """Pad ``tensor`` along dim 0 to ``target_rows`` rows with ``value``.

    Works for 1-D and 2-D tensors and for integer dtypes (the scale tensor is
    float32, the activation payload int8).
    """
    pad_size = int(target_rows) - tensor.shape[0]
    if pad_size <= 0:
        return tensor
    if tensor.dim() == 1:
        return torch.nn.functional.pad(tensor, (0, pad_size), value=value)
    return torch.nn.functional.pad(tensor, (0, 0, 0, pad_size), value=value)


def prequantize_int8(hidden_states: torch.Tensor, quant_fn=None):
    """Per-token dynamic quantize ``hidden_states`` to int8.

    ``quant_fn`` defaults to ``torch_npu.npu_dynamic_quant`` and is injectable
    so tests can run the same code path on CPU. The returned scale is the
    dequant multiplier (``x ~= q * scale``), one scalar per row.

    The quantization is row-wise, which is what makes it safe to run before a
    row-wise all-gather.
    """
    if quant_fn is None:
        import torch_npu

        quant_fn = lambda x: torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)  # noqa: E731
    return quant_fn(hidden_states)
