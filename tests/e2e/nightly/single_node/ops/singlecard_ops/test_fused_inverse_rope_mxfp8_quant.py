# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_inverse_rope_mxfp8_quant import fused_inverse_rope_mxfp8_quant


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 257])
def test_inverse_rope_quant_matches_separate_ops(tokens):
    if not get_current_hardware_profile().supports(HardwareCapability.FUSED_INVERSE_ROPE_MXFP8_QUANT):
        pytest.skip("Requires the A5 inverse RoPE + MXFP8 kernel")
    torch.manual_seed(tokens)
    x = torch.randn(tokens, 64, 512, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(tokens, 1, 1, 32, device="npu").repeat_interleave(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    packed, scales = fused_inverse_rope_mxfp8_quant(x, cos, sin)
    rotated = x.clone()
    DeviceOperator.apply_partial_rotary_inplace(rotated, cos, sin, start=448, end=512, inverse=True)
    ref, ref_scales = torch_npu.npu_dynamic_mx_quant(rotated.view(tokens, 8, 4096), dst_type=torch.float8_e4m3fn)
    assert torch.equal(packed.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(scales, ref_scales.view(torch.uint8))
    assert fused_inverse_rope_mxfp8_quant(x[:, :32], cos, sin) is None
