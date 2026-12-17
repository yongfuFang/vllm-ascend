find_program(INVERSE_ROPE_BISHENG bisheng HINTS "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin" REQUIRED)
set(kernel_lib "${CMAKE_CURRENT_BINARY_DIR}/libfused_inverse_rope_mxfp8_quant.so")
add_custom_command(
  OUTPUT "${kernel_lib}"
  COMMAND "${INVERSE_ROPE_BISHENG}" -x asc --npu-arch=dav-3510 -O3 -std=c++17 -fPIC -shared
          "-I${ASCEND_HOME_PATH}/aarch64-linux/asc/include" "${CMAKE_CURRENT_SOURCE_DIR}/kernel.asc"
          -o "${kernel_lib}" "-L${ASCEND_HOME_PATH}/lib64" -lascendcl -lruntime
  DEPENDS kernel.asc
  VERBATIM
)
add_custom_target(fused_inverse_rope_mxfp8_quant DEPENDS "${kernel_lib}")
install(FILES "${kernel_lib}" DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
