# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch_npu  # noqa: F401


@torch.inference_mode()
def test_engram_packed_staging():
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import allocate_mxfp8_lookup, stage_mxfp8_lookup

    ids = torch.tensor([[1, -1], [-1, 3], [0, 4]], device="npu", dtype=torch.int32)
    x = torch.randint(0, 120, (3, 512), dtype=torch.uint8)
    sf = torch.randint(100, 142, (3, 16), dtype=torch.uint8)
    packed, scales = allocate_mxfp8_lookup(5, 2, 256, "npu")
    packed.view(torch.uint8).fill_(1)
    scales.fill_(2)
    stage_mxfp8_lookup(x.npu().view(torch.float8_e4m3fn), sf.npu().view(torch.int16), ids, (packed, scales), 5)
    for source, target, pad in [(x, packed, 0), (sf, scales, 127)]:
        expected = torch.full((5, 2, source.size(1) // 2), pad, dtype=torch.uint8)
        expected[:3] = source.view(3, 2, -1)
        expected[:3][ids.cpu() < 0] = pad
        torch.testing.assert_close(target.view(torch.uint8).cpu().reshape_as(expected), expected)
