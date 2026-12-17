# DeepSeek V4.1 Flash on A5

The archived `engram-ep8.patch` reproduces experiments on the private engine
based on `59943b958`. Branch `dev-0.32.0-20261220` already includes the
vLLM-Ascend changes for Model Runner V2. Do not reapply the `ascend/` hunks.

## EP8 HBM Engram row sharding

Use a DeepEP-Ascend build that supports Engram fetch and synchronous
`EngramBuffer.write` from CPU weights into NPU HBM. If your extension already
supports both, skip the rebuild.

To reproduce the patched build, start in the vLLM-Ascend repository root
inside the target A5 environment with CANN and PyTorch activated. Use a fresh
checkout of [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend)
and apply only the two DeepEP C++ changes.

```bash
PATCH="$PWD/examples/disaggregated_prefill_v1/a5_private_59943b958/engram-ep8.patch"
git clone https://github.com/deepseek-ai/DeepEP-Ascend.git ../DeepEP-Ascend-row8
cd ../DeepEP-Ascend-row8
git checkout --detach f5ea3045ba7f5c181b10f804f1eabd572db7b431
git submodule update --init --recursive third-party/deep_jit
git apply -p2 --include='csrc/*' --check "$PATCH"
git apply -p2 --include='csrc/*' "$PATCH"
python3 -m pip install --no-build-isolation --no-deps .
cd - >/dev/null
python3 -c 'import deep_ep; from deep_ep import EngramBuffer; print(deep_ep.__file__)'
```

Check the imported path in the service environment before restarting.
Set `VLLM_USE_V2_MODEL_RUNNER=1`. After loading the model, look for
`Initialized EDP-row-sharded Engram HBM storage` in the worker logs.

The archived prefill run used EP8, DP8, TP1, PCP1 and native MXFP8 Engram
(24 heads of width 256). Set `cpu_offload=false`, `dp_shared_memory=false`
and `embedding_across_dp=true` in the Engram configuration and set
`engram_ep8_row_sharding=true` in the Ascend additional configuration.

On the archived 20K–40K text run (48 concurrent, 1,000 requests), the EPLB
baseline delivered 7.66 QPS and the tuned configuration delivered 9.54 QPS.
API server count, token budget, memory utilization and backend also changed.
This comparison measures the combined configuration.
