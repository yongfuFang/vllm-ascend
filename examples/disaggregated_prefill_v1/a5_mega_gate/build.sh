#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
set -euo pipefail
[[ $# == 0 ]] || exit 2
src=$(realpath "${DEEP_GEMM_SRC:?set DeepGEMM-Ascend checkout}")
magic=$(realpath "${MAGIC_ENUM_INCLUDE:?set magic_enum include directory}")
dj=$(realpath "${DEEP_JIT_INCLUDE:?set deep_jit include directory}")
[[ $(git -C "$src" rev-parse HEAD) == fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7 ]]
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.3
c=$ASCEND_HOME_PATH
py=/usr/local/python3.11.15
lib=$py/lib/python3.11/site-packages
mkdir mega_gate_runtime
cp -R "$src/csrc" "$src/LICENSE" mega_gate_runtime/
mkdir mega_gate_runtime/deep_gemm
cp -R "$src/deep_gemm/include" mega_gate_runtime/deep_gemm/
cp "$(dirname "$0")/gate.cpp" mega_gate_runtime/
cd mega_gate_runtime
# The host extension and the device JIT use different C++ dialects on 9.2.3.
sed -i 's/"-std=c++20"/"-std=c++17"/' csrc/jit/jit.hpp
sed -i 's@#include <type_traits>@#include <utility>@' deep_gemm/include/deep_gemm/common.hpp
"$c/tools/hcc/bin/aarch64-target-linux-gnu-g++" -std=c++20 -O2 -fPIC -shared \
    -fvisibility=hidden -fno-gnu-unique -I"$dj" -I"$magic" -Ideep_gemm/include \
    -I"$c/include" -I"$lib" -I"$lib/torch_npu/include" -I"$lib/torch/include" \
    -I"$lib/torch/include/torch/csrc/api/include" -I"$py/include/python3.11" gate.cpp \
    -L"$c/lib64" -L"$lib/torch_npu/lib" -L"$lib/torch/lib" -L"$py/lib" \
    -lascendcl -ltorch_npu -ltorch_python -ltorch -ltorch_cpu -lc10 \
    -static-libstdc++ -Wl,--exclude-libs,libstdc++.a -o _megag18.so
python3 -c 'import torch, torch_npu, _megag18; assert callable(_megag18.bf16_mega_gate)'
