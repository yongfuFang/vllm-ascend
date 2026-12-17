# SPDX-License-Identifier: Apache-2.0
import ctypes
from functools import cache
from pathlib import Path

import torch


@cache
def _load_kernel():
    library = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "libfused_inverse_rope_mxfp8_quant.so"))
    launch = library.launch_fused_inverse_rope_mxfp8_quant
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2
    launch.restype = None
    return launch


def fused_inverse_rope_mxfp8_quant(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Return packed WO-A activations and paired E8M0 scales for a contiguous A5 prefill tile."""
    if (
        x.device.type != "npu"
        or x.ndim != 3
        or x.shape[1:] != (64, 512)
        or x.dtype != torch.bfloat16
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
        or not all(t.device == x.device and t.is_contiguous() for t in (x, cos, sin))
    ):
        return None
    tokens = x.shape[0]
    if not 0 < tokens <= 65535 or cos.numel() != tokens * 64 or sin.shape != cos.shape:
        return None
    packed = torch.empty((tokens, 8, 4096), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((tokens, 8, 64, 2), device=x.device, dtype=torch.uint8)
    _load_kernel()(
        torch.npu.current_stream(x.device).npu_stream,
        *[tensor.data_ptr() for tensor in (x, cos, sin, packed, scales)],
        tokens,
        64,
    )
    return packed, scales
