// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>
#include "csrc/apis/mega_gate.hpp"
#include <torch_npu/csrc/core/npu/NPUStream.h>

aclrtStream deep_gemm::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}

PYBIND11_MODULE(_megag18, m) {
    m.def("init", &deep_gemm::init_jit);
    deep_gemm::mega_gate::register_apis(m);
}
