#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Route-before-gather helpers for the AllGather MoE path.

Expert selection is row-independent: ``_select_experts`` maps every row of
router logits to its own ``(top_k ids, top_k weights)`` pair and never mixes
rows. The AllGather MoE path therefore does not have to gather the
``[T, num_experts]`` router logits before routing; it can route the local rows
first and let ``prepare`` gather the much smaller ``[T, 2 * top_k]`` int32
payload instead.

The helpers below are deliberately free of vLLM and ``torch_npu`` imports so
that they can be unit-tested on a CPU-only host.
"""

import os
from functools import lru_cache

import torch

ROUTE_BEFORE_GATHER_ENV = "VLLM_ASCEND_MOE_ROUTE_BEFORE_GATHER"


@lru_cache(maxsize=1)
def route_before_gather_enabled() -> bool:
    """Whether route-before-gather is opted in, read once per process.

    Tests that need to flip the switch must clear this cache:
    ``route_before_gather_enabled.cache_clear()``.
    """
    return os.getenv(ROUTE_BEFORE_GATHER_ENV, "0").strip().lower() in ("1", "true")


def should_route_before_gather(
    *,
    comm_is_allgather: bool,
    has_router: bool,
    is_sequence_parallel: bool,
) -> bool:
    """Return True only for the plain, non-SP AllGather MoE path.

    MC2/All2All shard rows during ``prepare`` and the SP wrapper already
    gathers the MoE sequence, so those paths keep routing on prepared rows.
    """
    if not route_before_gather_enabled():
        return False
    return comm_is_allgather and has_router and not is_sequence_parallel


def pack_router_topk(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Pack ``(ids, weights)`` into one int32 payload for a single gather.

    The payload column layout is ``[top_k ids | top_k float32 weight bits]``.
    Both halves are forced to 4 bytes so a single all-gather carries both.

    Returns the ``[T, 2 * top_k]`` int32 payload and ``top_k``.
    """
    if topk_ids.dim() != 2 or topk_weights.dim() != 2:
        raise ValueError(
            f"route-before-gather expects 2-D topk tensors, got ids={tuple(topk_ids.shape)} "
            f"weights={tuple(topk_weights.shape)}"
        )
    if topk_ids.shape != topk_weights.shape:
        raise ValueError(
            f"route-before-gather needs matching topk shapes, got ids={tuple(topk_ids.shape)} "
            f"weights={tuple(topk_weights.shape)}"
        )
    # The packed union only has one 4-byte lane. Refuse other dtypes instead of
    # silently changing the numerics the MoE kernels would otherwise see.
    if topk_ids.dtype != torch.int32:
        raise TypeError(f"route-before-gather needs int32 topk ids, got {topk_ids.dtype}")
    if topk_weights.dtype != torch.float32:
        raise TypeError(f"route-before-gather needs float32 topk weights, got {topk_weights.dtype}")
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    payload = torch.cat([topk_ids, topk_weights.view(torch.int32)], dim=1)
    return payload, topk_ids.shape[1]


def unpack_router_topk(payload: torch.Tensor, num_topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a gathered payload back into ``(ids, weights)`` bit-exactly."""
    if payload.dim() != 2 or payload.dtype != torch.int32:
        raise ValueError(
            f"route-before-gather payload must be a 2-D int32 tensor, got shape={tuple(payload.shape)} "
            f"dtype={payload.dtype}"
        )
    if payload.shape[1] != 2 * num_topk:
        raise ValueError(f"route-before-gather payload width {payload.shape[1]} != 2 * top_k {2 * num_topk}")
    topk_ids = payload[:, :num_topk].contiguous()
    # `.contiguous()` makes the float32 dtype view legal for the sliced columns.
    topk_weights = payload[:, num_topk:].contiguous().view(torch.float32)
    return topk_ids, topk_weights
