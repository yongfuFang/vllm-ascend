# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import torch

from vllm_ascend.models.deepseek_v41.engram import edp_buffer
from vllm_ascend.models.deepseek_v41.engram.edp_buffer import ep8_row_range


def test_ep8_padded_rows_partition_every_checkpoint_row_exactly_once():
    for rows in (255, 256, 257, 384_000_017):
        ranges = [ep8_row_range(rows, rank) for rank in range(8)]
        assert ranges[0][0] == 0
        assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
        assert len({end - start for start, end in ranges}) == 1
        assert rows <= ranges[-1][1] < rows + 256
        assert ranges[-1][1] % 256 == 0


def test_scale_packing_preserves_rank_row_and_e8m0_byte_order(monkeypatch):
    # Use distinct bytes in both lanes of every int16 pack and on every rank.
    shards = torch.arange(8 * 3 * 8, dtype=torch.int64).to(torch.uint8).reshape(8, 3, 8)
    group = object()

    def gather(out, shard, *, group):
        assert group is buffer.group.device_group
        assert torch.equal(shard, shards[3])
        out.copy_(shards.flatten(0, 1))

    monkeypatch.setattr(edp_buffer.dist, "all_gather_into_tensor", gather)
    buffer = object.__new__(edp_buffer.EngramEpdBuffer)
    buffer.hidden = 256
    buffer.group = SimpleNamespace(world_size=8, device_group=group)
    buffer.tables = [SimpleNamespace(part_num_embeddings=3, weight_scale_inv=shards[3])]
    (packed,) = buffer._gather_scales(torch.device("cpu"))
    assert packed.dtype == torch.int16
    assert packed.shape == (24, 4)
    assert torch.equal(packed.view(torch.uint8), shards.flatten(0, 1))
