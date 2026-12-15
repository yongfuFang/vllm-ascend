# DeepSeek V4.1 Flash on A5

These patches reproduce experiments against the private engine tree based on
59943b958. They are distributed separately from the runtime on dev-v0.34.0.

## EP8 HBM Engram row sharding

Apply `engram-ep8.patch` from the parent containing both `ascend/` and
`DeepEP-Ascend/` (DeepEP base f5ea3045). Rebuild the DeepEP extension before
starting the engine. The patch relies on the private DeepEP Engram fetch and
CPU-source synchronous weight-loading interfaces.

The validated prefill topology used EP8, DP8, TP1 and native MXFP8 Engram
(24 heads of width 256). Set `cpu_offload=false`, `dp_shared_memory=false`
and `embedding_across_dp=true` in the Engram configuration and set
`engram_ep8_row_sharding=true` in the Ascend additional configuration.

On the archived 20K–40K text run (48 concurrent, 1,000 requests), the EPLB
baseline delivered 7.66 QPS and the tuned configuration delivered 9.54 QPS.
API server count, token budget, memory utilization and backend also changed.
This comparison measures the combined configuration.
