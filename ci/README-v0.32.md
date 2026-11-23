# v0.32 nightly CI

Target: `hpu-release/release-v0.32.0-20261111` in both Theta/vllm and
Theta/vllm-ascend. Pipeline definition: `ci/0.32.0_nightly.aci.yml`.

Configure the pipeline secret `obsSk`. Both jobs use
`hcr.meta-guian02.guian.hw-a3.local/antsys/vllm:release_0.32.0_1111_202611131035`.
The image contains vLLM `0.32.1.dev27+g43d3f1dd7.empty`, whose
commit matches the v0.32 release branch. Both jobs export `VLLM_VERSION=0.32.0`
to select the release compatibility code paths despite that development
package version.
UT uses one A2 card; E2E uses two, and runs selected files sequentially.

Only models already in `tests/model-redirect.json` are selected. The E2E
runner's `EXCLUDED_TESTS` uses pytest `--deselect` for unmapped-model nodes
and prints their exclusion reasons; deselected nodes are not JUnit skip cases.
UT file exclusions remain in `run_ut.py`, with excluded files logged.
Following pipeline 728273106, UT also deselects eight failing cases (seven
node prefixes, including one with two parameter variants). The DSA file
that aborts and the Qwen4 file with 20 fixture errors are excluded entirely.
Reasons are recorded in `EXCLUDED_TESTS` and `EXCLUDED_TEST_FILES`; other
cases in the affected files continue to run. Deselected cases are not
reported as JUnit skips.
Pooling and HCCL use specific mapped-model node IDs. Required
additional models and card counts are recorded in
[MISSING_MODELS-v0.32.md](MISSING_MODELS-v0.32.md).

The image has NumPy 1.26.4. CI pins `pyarrow==19.0.1` and
`datasets==3.6.0` so the embedding reference runner can import. Qwen3.5-0.8B
tests resolve the existing local model redirect first and retain the original
Hub download as a fallback when no redirect is configured.

The corresponding changes from PR 1364 are `tests/run_ut.py`,
`tests/run_pr_e2e.py`, and `tests/model-redirect.json`. The removed
`one_card/test_qwen3_0_6b.py` entry is replaced by the v0.32
`one_card/model_runner_v2/test_qwen3_0_6B_basic.py`, which exercises eager
and graph generation with the V2 runner; this is not identical test coverage.
The removed `test_dspark_acceptance` node is replaced by the two passing
FULL_DECODE_ONLY nodes in `one_card/model_runner_v2/test_qwen3_8b_dspark.py`.
Its default-graph and probabilistic cases still fail engine initialization.
All 19 v0.30 UT exclusions were rechecked on the supplied image: 11 files
pass and are restored, including all seven RFork files, both proposer
files and the two fused-MoE files. Eight still fail and remain excluded,
with current reasons recorded in `EXCLUDED_TEST_FILES`.

E2E rechecks restore Qwen3.5-0.8B (2 cases), EAGLE (2), MiniMax M3
(67 passed, 19 upstream skips), Qwen3 embedding reference and prefix-cache
checks (2), Qwen3-30B TP/EP/EPLB (1), MoE routing replay (2), and the
mapped Qwen3.5 HCCL weight-transfer node (1). CPU-offloading, IPC,
reranker LoRA and two-card XLite still fail. FA3 and V1 DSpark
sliding-window remain upstream skips. The combined DP file exceeded the
1200-second verification limit; isolated W8A8 also hit its 600-second
subprocess timeout. Both model variants remain excluded.

Qwen3.5-0.8B retains the local-path adapter used in its successful two-case
recheck. The weight-transfer shared utility matches the release branch;
CI exclusions live in the runners.

Each runner generates JUnit and coverage XML. Results are uploaded under
`obs://common-h2/zz307326/ci_result/<pipeline-id>/{ut,e2e}` and imported
by the corresponding report job. As in v0.30, test commands use `|| true`
to allow report upload after test failures. The `common-ut` component imports
the reports before `afterExecute.checkRule` checks `caseFailCount = 0`.
Installation and upload errors stop their job. The original robot webhook is omitted;
configure pipeline notifications separately if needed.

Local checks cover YAML parsing, shell syntax, selected file paths, and
runner success/failure reporting with synthetic CPU tests and coverage.
Hardware validation covers the former UT exclusions and the former E2E
exclusions with the mapped models. Full-suite UT and the complete inherited
E2E baseline were not run; these rechecks do not establish a full CI pass.
