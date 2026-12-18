# A5 上的 V4.1 Flash 预填充路由

基于 fd774174、CANN 9.2.3 和 Python 3.11.15。P 和 D 使用相同的 vllm_ascend 代码。更新代码后仍需单独提供支持 EngramBuffer 的 DeepEP 构建和可选的 MegaGate 扩展。保留镜像自带的 MegaMoE。

已有匹配的扩展时，将包含 `_megag18.so` 和 `deep_gemm/include` 的目录加入两端的 PYTHONPATH。需要自行构建时，在 A5 引擎容器的空目录中设置以下环境变量并运行本目录的 `bash build.sh`。

- `DEEP_GEMM_SRC` 指向 [DeepGEMM-Ascend fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) 的干净 Git 检出目录。
- `MAGIC_ENUM_INCLUDE` 和 `DEEP_JIT_INCLUDE` 分别指向 magic_enum 和 deep_jit 的 include 目录。使用绝对路径。

将产物目录 `$PWD/mega_gate_runtime` 加入 PYTHONPATH。P 使用 HBM EP8、TP1、eager、8192 调度额度和动态 EPLB（32 个冗余专家），D 使用 CPU 共享表并关闭 EPLB。两端就绪后再启动 Conductor。

在 P 端施加长输入负载，日志出现 `MegaGate active for EP8 prefill` 表示已调用融合算子。仅 8184、8188、8192 行的适配层可能命中。缺少扩展时保留原路由，安装不完整时检查 JIT 头文件和动态库。D 端无需出现此日志。
