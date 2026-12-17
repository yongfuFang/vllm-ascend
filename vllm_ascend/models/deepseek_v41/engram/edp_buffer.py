# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EDP-row-sharded Engram storage and remote HBM lookup."""

from collections.abc import Sequence

import torch
import torch.distributed as dist
from vllm.logger import logger


def allocate_mxfp8_lookup(tokens, heads, width, device):
    k = heads * width
    return (
        torch.zeros((tokens, k), dtype=torch.float8_e4m3fn, device=device),
        torch.full((tokens, k // 64, 2), 127, dtype=torch.uint8, device=device),
    )


def stage_mxfp8_lookup(values, scales, hashes, out, output_tokens):
    """Publish both fetch outputs to graph-stable WKV inputs, zeroing invalid heads and padded tokens."""
    from vllm.triton_utils import triton

    from vllm_ascend.ops.triton.engram_lookup import _stage_engram_mxfp8_kernel
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    if not 0 <= hashes.shape[0] <= output_tokens <= out[0].shape[0]:
        raise ValueError("Invalid Engram output length")
    if output_tokens:
        init_device_properties_triton()
        heads = hashes.shape[1]
        width = values.shape[1] // heads
        _stage_engram_mxfp8_kernel[(output_tokens, triton.cdiv(heads * width, 1024))](
            values.view(torch.uint8),
            scales,
            hashes,
            out[0].view(torch.uint8),
            out[1].view(torch.int16),
            hashes.shape[0],
            HEADS=heads,
            WIDTH=width,
            BLOCK=1024,
        )


def ep8_row_range(total_rows: int, rank: int) -> tuple[int, int]:
    """DeepEP uses equal rank intervals in a logical table padded to 256 rows."""
    rows_per_rank = ((total_rows + 255) // 256 * 256) // 8
    return rank * rows_per_rank, (rank + 1) * rows_per_rank


class EngramEpdBuffer:
    """Keep each EDP rank's Engram rows in HBM and fetch local token rows."""

    def __init__(self, tables: Sequence, max_tokens: int) -> None:
        if not tables or max_tokens <= 0:
            raise ValueError("EDP Engram storage needs tables and a positive token capacity")
        self.tables = tuple(tables)
        self.group = tables[0]._engram_dp_group
        if self.group is None or self.group.world_size <= 1:
            raise ValueError("EDP-row-sharded Engram requires a multi-rank Engram DP group")
        if any(table._engram_dp_group is not self.group for table in tables):
            raise ValueError("all EDP-sharded Engram tables must use the same EDP group")
        self.max_tokens = max_tokens
        self.num_heads = tables[0].n_hash_cols
        self.hidden = tables[0].dim
        self.dtype = tables[0].storage_dtype
        if self.dtype != torch.float8_e4m3fn:
            raise ValueError("EP8 Engram HBM fetch requires native MXFP8")
        if any(
            table.n_hash_cols != self.num_heads or table.dim != self.hidden or table.storage_dtype != self.dtype
            for table in tables
        ):
            raise ValueError("EDP Engram tables must have a uniform head and row layout")

        try:
            from deep_ep import EngramBuffer
        except ImportError as exc:
            raise RuntimeError("high-EDP Engram row sharding requires DeepEP-Ascend with EngramBuffer support") from exc

        self.runtime = None
        self._closed = False
        device = torch.device("npu", torch.npu.current_device())
        entries_per_layer = [table.part_num_embeddings for table in tables]
        num_sf_packs = self._num_sf_packs()
        num_gpu_bytes, num_storage_bytes = EngramBuffer.get_storage_size_hint(
            self.group.device_group,
            entries_per_layer,
            self.hidden,
            max_tokens,
            self.num_heads,
            self.dtype,
            num_sf_packs,
        )
        num_qps, qp_depth, restrict_rd_atomic = EngramBuffer.get_theoretical_config(
            self.group.device_group,
            len(tables),
            max_tokens,
            self.num_heads,
        )
        # DeepEP allocates outside the Torch allocator after checkpoint loading.
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
        logger.info("Engram before DeepEP allocation: %.2f GiB free", torch.npu.mem_get_info(device)[0] / 2**30)
        runtime = EngramBuffer(
            group=self.group.device_group,
            num_gpu_bytes=num_gpu_bytes,
            num_rdma_storage_bytes=num_storage_bytes,
            use_cpu_rdma_storage=False,
            num_allocated_qps=num_qps,
            qp_depth=qp_depth,
            restrict_rd_atomic=restrict_rd_atomic,
            explicitly_destroy=True,
            # Allow the A5 allocator to use ordinary pages when 1 GiB pages are unavailable.
            use_huge1g_page=False,
        )
        self.runtime = runtime
        try:
            runtime.set_config(entries_per_layer, self.hidden, max_tokens, self.num_heads, self.dtype, num_sf_packs)
            # The matched DeepEP-Ascend extension accepts CPU sources for synchronous H2D.
            weights = [table.weight.detach().contiguous() for table in tables]
            if any(not weight.is_cpu for weight in weights):
                raise RuntimeError("Engram row shards must be staged on CPU")
            scales = self._gather_scales(device) if num_sf_packs else None
            runtime.write(weights, sfs=scales)
            # The source tensors may be host-UVA aliases.  Fence the HBM copy
            # before dropping those aliases so the buffer owns the only live
            # storage used after model loading.
            torch.npu.synchronize()
            for table in tables:
                # Keep parameter identity and loader attributes. Reload must rebuild the buffer.
                table.weight.data = table.weight.data.new_empty(0)
                table.weight_scale_inv.data = table.weight_scale_inv.data.new_empty(0)
        except BaseException:
            self.close()
            raise
        logger.info(
            "Initialized EDP-row-sharded Engram HBM storage: %d layers, EDP=%d, rows/layer/rank=%d",
            len(tables),
            self.group.world_size,
            entries_per_layer[0],
        )

    def _num_sf_packs(self) -> int:
        groups = self.hidden // 32
        if self.hidden % 32 or groups % 2:
            raise ValueError("MXFP8 Engram rows need an even number of group-32 scales")
        return groups // 2

    def _gather_scales(self, device: torch.device) -> list[torch.Tensor]:
        packed_scales = []
        scale_groups = self.hidden // 32
        for table in self.tables:
            local = table.weight_scale_inv.detach().to(device=device, non_blocking=True).contiguous()
            if local.dtype != torch.uint8 or local.shape != (table.part_num_embeddings, scale_groups):
                raise ValueError("MXFP8 Engram scale shards must be uint8 with one E8M0 per 32 values")
            all_scales = torch.empty(
                (self.group.world_size * table.part_num_embeddings, scale_groups), dtype=torch.uint8, device=device
            )
            dist.all_gather_into_tensor(all_scales, local, group=self.group.device_group)
            packed_scales.append(all_scales.view(torch.int16).contiguous())
        return packed_scales

    def fetch(self, indices: torch.Tensor, *, packed_outputs=None, output_tokens=None):
        """Fetch all local layers in one collective and stage packed WKV inputs or return BF16 rows."""
        if self._closed or self.runtime is None:
            raise RuntimeError("EDP Engram buffer is closed")
        if indices.ndim != 3 or indices.shape[0] != len(self.tables) or indices.shape[2] != self.num_heads:
            raise ValueError("EDP Engram hashes must have shape [layers, local_tokens, heads]")
        if indices.shape[1] > self.max_tokens:
            raise ValueError("Engram token count exceeds the EDP receive-buffer capacity")
        if indices.dtype != torch.int32 or indices.device.type != "npu":
            raise ValueError("EDP Engram hashes must be int32 NPU tensors")

        from .npu import dequantize_fetched_engram_mxfp8

        hooks = self.runtime.fetch(indices.clamp_min(0).contiguous(), use_tma_aligned_col_major_sf=False)
        if packed_outputs is not None:
            for hook, ids, out in zip(hooks, indices.unbind(0), packed_outputs, strict=True):
                values, scales = hook()
                stage_mxfp8_lookup(values, scales, ids, out, output_tokens)
            return packed_outputs
        return [
            dequantize_fetched_engram_mxfp8(*hook(), layer_indices, self.hidden).flatten(1)
            for hook, layer_indices in zip(hooks, indices.unbind(0), strict=True)
        ]

    def close(self) -> None:
        if self._closed:
            return
        runtime = self.runtime
        if runtime is not None:
            runtime.destroy()
        self.runtime = None
        self._closed = True
