# 暂缓验证的模型

本次只使用 PR 1364 的 `tests/model-redirect.json` 中已有模型。以下模型未在该映射中，暂不下载、不加入 CI 执行名单；这不代表模型或测试失败。

| 需要的模型 ID | 对应测试 | 卡数 | 当前处理 |
| --- | --- | --- | --- |
| `zai-org/GLM-5.1` | `two_card/rlhf/state_transitions/test_hccl_weight_transfer.py` 的 `glm-5.1-sfa-derived-kv` 参数 | 2 | 按映射策略跳过；已停止此前的元数据预取。单卡 IPC 路径也由上游显式跳过该模型。 |
| `kylesayrs/DeepSeek-V4-Flash-bf16` | `one_card/rlhf/state_transitions/test_npu_ipc_weight_transfer.py`、`two_card/rlhf/state_transitions/test_hccl_weight_transfer.py` 的 `deepseek-v4-flash-bf16-derived-gate` 参数 | 1 / 2 | 缺少映射，且上游还有 attention-sink / HCCL 问题的跳过标记；补齐模型后仍需确认该标记。 |
| `intfloat/multilingual-e5-small` | `one_card/pooling/test_embedding.py::test_embed_models_correctness` 的对应模型参数 | 1 | 仅选择已映射的 Qwen3 embedding 参数，该参数暂缓。 |
| `BAAI/bge-m3` | `one_card/pooling/test_embedding.py::test_bge_m3_correctness` | 1 | 不加入本次执行名单。 |

表中测试路径相对于 `tests/e2e/pull_request/`。后续验证需要提供相应的模型市场镜像地址或可用本地模型路径，再补充模型映射和流水线下载步骤。

缺模型的排除策略集中在 `tests/run_pr_e2e.py` 的 `EXCLUDED_TESTS` 中，通过 pytest `--deselect` 筛除具体参数节点，并打印包含模型 ID 的排除原因。Pooling 和 HCCL 的执行名单仅选择已有映射的参数。UT 的文件级排除集中在 `tests/run_ut.py` 的 `EXCLUDED_TEST_FILES`，当前复测范围没有新增缺模型 UT。共享 fixture 保持 release 分支原实现。

`one_card/test_qwen3_5_0_8b.py` 的模型已在映射中，保留优先使用本地映射、未配置时回退 HF 下载的适配，并已恢复到 E2E 执行名单；该版本的两个用例此前均已通过。

另有 `four_card/rlhf/consistency/test_batch_invariant_tp4.py` 需要 4 卡，本次双卡环境暂未验证。
