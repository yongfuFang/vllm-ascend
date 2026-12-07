# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""CPU tests for COMM-6: quantize MoE activations before the DP/PCP gathers.

Two layers are covered:

* the numerics helpers in ``prepare_prequant`` (pure torch, no NPU/vLLM
  runtime needed), including the gather-order equivalence proof;
* the ``PrepareAndFinalizeWithAllGather._prepare_with_dp_group`` wiring with
  fake process groups, which needs the regular vLLM test environment.
"""

import contextlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.ops.fused_moe.prepare_prequant import (
    PREQUANT_ENV,
    SCALE_PAD_VALUE,
    pad_rows,
    prequant_allowed_by_source,
    prequant_applicable,
    prequant_requested,
    quant_type_name,
    require_router_weight_input_dtype,
    router_weight_on_input,
    should_prequant,
)
from vllm_ascend.quantization.quant_type import QuantType


class FakeQuantType:
    """Stand-in for ``QuantType`` so these tests do not import the package."""

    def __init__(self, name):
        self.name = name


def reference_dynamic_quant(x: torch.Tensor, dst_type=None):
    """CPU stand-in for ``torch_npu.npu_dynamic_quant(dst_type=torch.int8)``.

    Per-token symmetric int8 quantization: ``q ~= x / scale`` with
    ``scale = max|x_row| / 127``. Returns the dequant multiplier, one scalar
    per row, matching the kernel contract.
    """
    max_abs = x.abs().float().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
    quantized = torch.round(x.float() / scale).clamp(-128, 127).to(torch.int8)
    return quantized, scale


def gather_repeat(tensor: torch.Tensor, world_size: int, dim: int = 0) -> torch.Tensor:
    """Fake all-gather: every rank holds an identical copy of ``tensor``."""
    return tensor.repeat(*([world_size] + [1] * (tensor.dim() - 1)))


class TestPrequantHelpers(unittest.TestCase):
    def test_env_flag_defaults_on(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(prequant_requested())
            self.assertTrue(should_prequant(FakeQuantType("W4A8"), 2, 8))

    def test_env_flag_values(self):
        for value in ("1", "true", "TRUE", "yes", "on"):
            self.assertTrue(prequant_requested(value), value)
        for value in ("0", "false", "", "off", "2"):
            self.assertFalse(prequant_requested(value), value)

    def test_only_int8_activation_schemes_prequant(self):
        for name in ("W8A8", "W4A8"):
            self.assertTrue(should_prequant(FakeQuantType(name), 2, 8, env="1"), name)
        for name in ("NONE", "W4A16", "W8A8MXFP", "W4A8MXFP", "W4A4MXFP", "W8A8FP", "W4A16MXFP"):
            self.assertFalse(should_prequant(FakeQuantType(name), 2, 8, env="1"), name)

    def test_single_rank_falls_back(self):
        self.assertFalse(should_prequant(FakeQuantType("W4A8"), 1, 1, env="1"))
        self.assertTrue(should_prequant(FakeQuantType("W4A8"), 1, 8, env="1"))
        self.assertTrue(should_prequant(FakeQuantType("W4A8"), 2, 1, env="1"))

    def test_quant_type_name_accepts_raw_strings(self):
        self.assertEqual(quant_type_name(FakeQuantType("W4A8")), "W4A8")
        self.assertEqual(quant_type_name("W8A8"), "W8A8")

    def test_allow_prequant_vetoes_a_would_be_prequant(self):
        """The guard is a hard veto on top of the scheme/topology decision."""
        self.assertTrue(should_prequant(FakeQuantType("W8A8"), 2, 8, env="1"))
        self.assertFalse(should_prequant(FakeQuantType("W8A8"), 2, 8, env="1", allow_prequant=False))
        # The veto also keeps the kill-switch/single-rank fallbacks intact.
        self.assertFalse(should_prequant(FakeQuantType("W8A8"), 1, 1, env="1", allow_prequant=False))

    def test_router_weight_on_input_reads_layer_then_config(self):
        # The layer is the primary owner of the flag.
        self.assertIs(router_weight_on_input(SimpleNamespace(apply_router_weight_on_input=True)), True)
        self.assertIs(router_weight_on_input(SimpleNamespace(apply_router_weight_on_input=False)), False)
        # A nested MoE config is the forward-compatible secondary source.
        nested = SimpleNamespace(moe_config=SimpleNamespace(apply_router_weight_on_input=True))
        self.assertIs(router_weight_on_input(nested), True)
        # The layer value wins over a conflicting config value.
        both = SimpleNamespace(
            apply_router_weight_on_input=False,
            moe_config=SimpleNamespace(apply_router_weight_on_input=True),
        )
        self.assertIs(router_weight_on_input(both), False)
        # Absent everywhere -> unknown.
        self.assertIsNone(router_weight_on_input(SimpleNamespace()))
        self.assertIsNone(router_weight_on_input(SimpleNamespace(moe_config=SimpleNamespace())))
        self.assertIsNone(router_weight_on_input(None))

    def test_lora_batch_blocks_a_would_be_prequant(self):
        """Quantized MoE LoRA requires bf16 activations before routing."""
        self.assertTrue(prequant_applicable(FakeQuantType("W8A8"), 2, 8, env="1"))
        self.assertFalse(should_prequant(FakeQuantType("W8A8"), 2, 8, env="1", lora_active=True))
        self.assertFalse(
            should_prequant(FakeQuantType("W4A8"), 2, 8, env="1", lora_active=True, allow_prequant=False)
        )
        # An inactive LoRA context does not change the decision by itself.
        self.assertTrue(should_prequant(FakeQuantType("W8A8"), 2, 8, env="1", lora_active=False))

    def test_require_router_weight_input_dtype_accepts_float_activations(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            require_router_weight_input_dtype(dtype)  # must not raise

    def test_require_router_weight_input_dtype_rejects_quantized(self):
        """``token_dispatch`` cannot scale int8/fp8/fp4 by topk_weights."""
        for dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(RuntimeError, "apply_router_weight_on_input"):
                require_router_weight_input_dtype(dtype)

    def test_prequant_allowed_by_source_directions(self):
        on = SimpleNamespace(apply_router_weight_on_input=True)
        off = SimpleNamespace(apply_router_weight_on_input=False)
        unknown = SimpleNamespace()
        self.assertFalse(prequant_allowed_by_source(on, unknown=True))
        self.assertFalse(prequant_allowed_by_source(on, unknown=False))
        self.assertTrue(prequant_allowed_by_source(off, unknown=True))
        self.assertTrue(prequant_allowed_by_source(off, unknown=False))
        # Unknown follows the caller's conservative direction: the layer call
        # site refuses, a config without the field defers to the caller.
        self.assertTrue(prequant_allowed_by_source(unknown, unknown=True))
        self.assertFalse(prequant_allowed_by_source(unknown, unknown=False))

    def test_gather_order_equivalence_per_token(self):
        """Quantize-then-gather equals gather-then-quantize for every real row.

        This is the physical premise of COMM-6: per-token dynamic quant is a
        row-wise function, so the row order introduced by the gather is
        irrelevant.
        """
        torch.manual_seed(0)
        local, hidden = 3, 16
        rank_inputs = [torch.randn(local, hidden, dtype=torch.bfloat16) for _ in range(4)]

        # Legacy: gather bf16 first, quantize the gathered tensor.
        gathered = torch.cat(rank_inputs, dim=0)
        legacy_q, legacy_scale = reference_dynamic_quant(gathered)

        # COMM-6: quantize locally, then gather payload and scale.
        new_q = torch.cat([reference_dynamic_quant(rank)[0] for rank in rank_inputs], dim=0)
        new_scale = torch.cat([reference_dynamic_quant(rank)[1] for rank in rank_inputs], dim=0)

        self.assertEqual(new_q.dtype, torch.int8)
        torch.testing.assert_close(new_q, legacy_q, rtol=0, atol=0)
        torch.testing.assert_close(new_scale, legacy_scale, rtol=0, atol=0)

        # Round trip through dequant: identical activation seen by gmm1.
        torch.testing.assert_close(new_q.float() * new_scale, legacy_q.float() * legacy_scale, rtol=0, atol=0)

    def test_padding_rows_after_quantization(self):
        """Padding int8 rows are zero; scale padding is neutral (1.0)."""
        torch.manual_seed(1)
        hidden_states = torch.randn(3, 8, dtype=torch.bfloat16)
        quantized, scale = reference_dynamic_quant(hidden_states)

        padded_hidden = pad_rows(quantized, 5)
        padded_scale = pad_rows(scale, 5, SCALE_PAD_VALUE)

        self.assertEqual(padded_hidden.shape, (5, 8))
        self.assertEqual(padded_hidden.dtype, torch.int8)
        self.assertTrue(torch.equal(padded_hidden[3:], torch.zeros(2, 8, dtype=torch.int8)))
        torch.testing.assert_close(padded_scale[3:], torch.full((2, 1), SCALE_PAD_VALUE))

        # Zero int8 rows dequantize to zero for the neutral scale, so padding
        # cannot leak a non-zero value into gmm1.
        torch.testing.assert_close(padded_hidden[3:].float() * padded_scale[3:], torch.zeros(2, 8))

    def test_padding_zero_rows_quantize_to_zero(self):
        """Padding in bf16 before quantization also yields zero payload rows."""
        torch.manual_seed(2)
        hidden_states = torch.randn(3, 8, dtype=torch.bfloat16)
        padded_bf16 = pad_rows(hidden_states, 5)
        padded_q, padded_scale = reference_dynamic_quant(padded_bf16)

        # Reference quant of a zero row: payload zero, finite scale.
        self.assertTrue(torch.equal(padded_q[3:], torch.zeros(2, 8, dtype=torch.int8)))
        self.assertTrue(torch.isfinite(padded_scale).all())

        # Byte-identical to quantizing the real rows alone.
        real_q, real_scale = reference_dynamic_quant(hidden_states)
        torch.testing.assert_close(padded_q[:3], real_q, rtol=0, atol=0)
        torch.testing.assert_close(padded_scale[:3], real_scale, rtol=0, atol=0)

        # Payload equivalence against the legacy gather-then-quant path.
        legacy_q, _ = reference_dynamic_quant(padded_bf16)
        torch.testing.assert_close(legacy_q, padded_q, rtol=0, atol=0)

    def test_pad_rows_supports_1d_and_noop(self):
        one_d = torch.arange(4, dtype=torch.int32)
        padded = pad_rows(one_d, 6)
        self.assertEqual(padded.tolist(), [0, 1, 2, 3, 0, 0])
        self.assertIs(pad_rows(one_d, 4), one_d)
        self.assertIs(pad_rows(one_d, 2), one_d)

    def test_scale_tensor_layout_is_per_token(self):
        """The kernel returns one scale per row, which is what DP/PCP gather."""
        hidden_states = torch.randn(7, 64, dtype=torch.bfloat16)
        quantized, scale = reference_dynamic_quant(hidden_states)
        self.assertEqual(quantized.shape, hidden_states.shape)
        self.assertEqual(scale.shape[0], hidden_states.shape[0])
        self.assertEqual(scale.dtype, torch.float32)


class TestPrepareWithDpGroupPrequant(unittest.TestCase):
    """Wiring tests for ``_prepare_with_dp_group`` (needs vLLM + torch_npu)."""

    def setUp(self):
        try:
            from vllm.model_executor.layers.fused_moe import FusedMoEConfig

            from vllm_ascend.ops.fused_moe import prepare_finalize
        except ImportError as exc:  # pragma: no cover - CPU-only sandboxes
            self.skipTest(f"vllm test environment unavailable: {exc}")

        self.prepare_finalize = prepare_finalize
        self.quant_patch = patch("torch_npu.npu_dynamic_quant", side_effect=reference_dynamic_quant, create=True)
        self.quant_patch.start()
        self.addCleanup(self.quant_patch.stop)

        self.moe_config = MagicMock(spec=FusedMoEConfig)
        self.moe_config.is_sequence_parallel = False
        self.moe_config.tp_size = 1
        self.moe_config.tp_group = MagicMock()
        self.moe_config.ep_size = 1

        self.dp_group = MagicMock()
        self.dp_group.world_size = 2
        self.pcp_group = MagicMock()
        self.pcp_group.world_size = 2
        self.moe_config.dp_group = self.dp_group
        self.dp_group.all_gather.side_effect = lambda tensor, dim: gather_repeat(tensor, 2, dim)
        self.pcp_group.all_gather.side_effect = lambda tensor, dim: gather_repeat(tensor, 2, dim)

        self.context_patch = patch.object(
            prepare_finalize,
            "_EXTRA_CTX",
            max_tokens_across_dp=4,
            max_tokens_across_pcp=8,
        )
        self.context_patch.start()
        self.addCleanup(self.context_patch.stop)
        self.pcp_patch = patch.object(prepare_finalize, "get_pcp_group", return_value=self.pcp_group)
        self.pcp_patch.start()
        self.addCleanup(self.pcp_patch.stop)
        self.mx_alg_patch = patch.object(prepare_finalize, "get_dynamic_mx_quant_scale_alg", return_value=0)
        self.mx_alg_patch.start()
        self.addCleanup(self.mx_alg_patch.stop)
        self.device_patch = patch.object(prepare_finalize, "_device_supports_prequant", return_value=True)
        self.device_patch.start()
        self.addCleanup(self.device_patch.stop)

    def _make_layer(self, dp_size=2, pcp_size=2):
        self.moe_config.dp_size = dp_size
        self.moe_config.pcp_size = pcp_size
        return self.prepare_finalize.PrepareAndFinalizeWithAllGather(self.moe_config)

    def _inputs(self):
        torch.manual_seed(7)
        hidden_states = torch.randn(3, 8, dtype=torch.bfloat16)
        router_logits = torch.randn(3, 2, dtype=torch.bfloat16)
        return hidden_states, router_logits

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_prequant_int8_gathers_payload_and_scale(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()

        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))

        # Local rows padded to 4, then gathered over DP (x2) and PCP (x2).
        expected_rows = 4 * 2 * 2
        self.assertEqual(out.hidden_states.dtype, torch.int8)
        self.assertEqual(out.hidden_states.shape, (expected_rows, 8))
        self.assertIsNotNone(out.pertoken_scale)
        self.assertEqual(out.pertoken_scale.dtype, torch.float32)
        self.assertEqual(out.pertoken_scale.shape[0], expected_rows)

        # Router logits keep bf16 and are gathered on the same rows.
        self.assertEqual(out.router_logits.dtype, torch.bfloat16)
        self.assertEqual(out.router_logits.shape[0], expected_rows)

        # Expected: pad bf16 -> quantize -> repeat the DP and PCP gathers.
        padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, 1))
        expected_q, expected_scale = reference_dynamic_quant(padded)
        expected_q = gather_repeat(expected_q, 2)
        expected_scale = gather_repeat(expected_scale, 2)
        # PCP padding uses the neutral scale; the gathered DP block is 8 rows.
        expected_scale = pad_rows(expected_scale, 8, SCALE_PAD_VALUE)
        expected_q = pad_rows(expected_q, 8)
        expected_q = gather_repeat(expected_q, 2)
        expected_scale = gather_repeat(expected_scale, 2)

        torch.testing.assert_close(out.hidden_states, expected_q, rtol=0, atol=0)
        torch.testing.assert_close(out.pertoken_scale, expected_scale, rtol=0, atol=0)
        self.assertEqual(self.dp_group.all_gather.call_count, 3)
        self.assertEqual(self.pcp_group.all_gather.call_count, 3)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_equivalent_to_gather_then_quantize(self):
        """End-to-end: the experts see the same activations as the legacy path."""
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))

        # Legacy reference: bf16 pad + gather, then quantize.
        padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, 1))
        legacy_bf16 = gather_repeat(padded, 2)
        legacy_bf16 = torch.nn.functional.pad(legacy_bf16, (0, 0, 0, 8 - legacy_bf16.shape[0]))
        legacy_bf16 = gather_repeat(legacy_bf16, 2)
        legacy_q, legacy_scale = reference_dynamic_quant(legacy_bf16)

        # Comparing dequantized values covers real rows (exact) and padding
        # rows (zero payload, finite scale on both sides).
        torch.testing.assert_close(out.hidden_states.float() * out.pertoken_scale, legacy_q.float() * legacy_scale)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_unsupported_quant_type_keeps_bf16(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        for name in ("NONE", "W8A8MXFP", "W4A8MXFP", "W4A4MXFP", "W4A16"):
            with self.subTest(quant_type=name):
                out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType(name))
                self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
                self.assertIsNone(out.pertoken_scale)

    @patch.dict(os.environ, {PREQUANT_ENV: "0"})
    def test_kill_switch_keeps_bf16(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))
        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)

    @patch.dict(os.environ, {PREQUANT_ENV: "0"})
    def test_flag_off_reproduces_legacy_bf16_gather(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))

        legacy_hidden = torch.nn.functional.pad(hidden_states, (0, 0, 0, 1))
        legacy_hidden = gather_repeat(legacy_hidden, 2)
        legacy_hidden = torch.nn.functional.pad(legacy_hidden, (0, 0, 0, 8 - legacy_hidden.shape[0]))
        legacy_hidden = gather_repeat(legacy_hidden, 2)
        legacy_router = torch.nn.functional.pad(router_logits, (0, 0, 0, 1))
        legacy_router = gather_repeat(legacy_router, 2)
        legacy_router = torch.nn.functional.pad(legacy_router, (0, 0, 0, 8 - legacy_router.shape[0]))
        legacy_router = gather_repeat(legacy_router, 2)

        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)
        torch.testing.assert_close(out.hidden_states, legacy_hidden, rtol=0, atol=0)
        torch.testing.assert_close(out.router_logits, legacy_router, rtol=0, atol=0)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_single_rank_keeps_bf16(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer(dp_size=1, pcp_size=1)
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))
        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)
        self.dp_group.all_gather.assert_not_called()
        self.pcp_group.all_gather.assert_not_called()

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_dp_only_prequant(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer(dp_size=2, pcp_size=1)
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W8A8"))
        self.assertEqual(out.hidden_states.dtype, torch.int8)
        self.assertEqual(out.hidden_states.shape[0], 8)
        self.assertEqual(out.pertoken_scale.shape[0], 8)
        self.assertEqual(self.dp_group.all_gather.call_count, 3)
        self.pcp_group.all_gather.assert_not_called()

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_pcp_only_prequant(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer(dp_size=1, pcp_size=2)
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W8A8"))
        self.assertEqual(out.hidden_states.dtype, torch.int8)
        # 3 local rows -> pad to max_tokens_across_pcp (8) -> PCP gather x2.
        self.assertEqual(out.hidden_states.shape[0], 16)
        self.assertEqual(out.pertoken_scale.shape[0], 16)
        self.assertEqual(self.pcp_group.all_gather.call_count, 3)
        self.dp_group.all_gather.assert_not_called()

    def _plain_config(self, **overrides):
        """Config stand-in that can carry arbitrary attributes (no spec)."""
        values = dict(
            dp_size=2,
            pcp_size=2,
            is_sequence_parallel=False,
            dp_group=self.dp_group,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_router_weight_on_input_vetoes_prequant(self):
        """Guard priority 2: the call site passes allow_prequant=False."""
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()

        with patch.object(self.prepare_finalize.logger, "warning_once") as warn:
            out = layer.prepare(
                hidden_states,
                router_logits,
                quant_type=FakeQuantType("W4A8"),
                allow_prequant=False,
            )

        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)
        warn.assert_called_once()
        self.assertIn("apply_router_weight_on_input", warn.call_args[0][0])
        self.assertIn("int8", warn.call_args[0][0])
        # The bf16 gather still happens; only quantization is skipped.
        self.assertEqual(self.dp_group.all_gather.call_count, 2)
        self.assertEqual(self.pcp_group.all_gather.call_count, 2)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_router_weight_on_input_false_keeps_prequant(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        out = layer.prepare(
            hidden_states,
            router_logits,
            quant_type=FakeQuantType("W4A8"),
            allow_prequant=True,
        )
        self.assertEqual(out.hidden_states.dtype, torch.int8)
        self.assertIsNotNone(out.pertoken_scale)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_config_router_weight_flag_vetoes_prequant(self):
        """Guard priority 1: a config that carries the flag wins by itself."""
        hidden_states, router_logits = self._inputs()
        config = self._plain_config(apply_router_weight_on_input=True)
        layer = self.prepare_finalize.PrepareAndFinalizeWithAllGather(config)

        with patch.object(self.prepare_finalize.logger, "warning_once") as warn:
            out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))

        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)
        warn.assert_called_once()

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_config_without_flag_defers_to_caller(self):
        """A config without the field must not disable the feature by itself."""
        hidden_states, router_logits = self._inputs()
        config = self._plain_config(apply_router_weight_on_input=False)
        layer = self.prepare_finalize.PrepareAndFinalizeWithAllGather(config)
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))
        self.assertEqual(out.hidden_states.dtype, torch.int8)

        # And an entirely absent attribute is equally non-authoritative.
        config = self._plain_config()
        layer = self.prepare_finalize.PrepareAndFinalizeWithAllGather(config)
        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W4A8"))
        self.assertEqual(out.hidden_states.dtype, torch.int8)

    # -- LoRA batches must stay bf16 ----------------------------------------

    @staticmethod
    def _lora_context(no_lora: bool):
        return SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=no_lora))

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_lora_batch_skips_prequant(self):
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        layer.lora_context = self._lora_context(no_lora=False)

        with patch.object(self.prepare_finalize.logger, "warning_once") as warn:
            out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W8A8"))

        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)
        warn.assert_called_once()
        self.assertIn("LoRA", warn.call_args[0][0])

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_lora_idle_batch_keeps_bf16_for_rank_consistency(self):
        """The veto follows the layer wiring, so every DP rank agrees.

        ``punica_wrapper.no_lora`` describes only this rank's batch. Under DP
        one rank can carry a LoRA request while another does not; deciding
        per rank would make the all-gather payload int8 on one rank and bf16
        on another.
        """
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        layer.lora_context = self._lora_context(no_lora=True)

        with patch.object(self.prepare_finalize.logger, "warning_once") as warn:
            out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W8A8"))

        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)
        warn.assert_called_once()

    def test_lora_free_layer_still_prequants(self):
        """No ``lora_context`` means no LoRA on any rank; COMM-6 stays on."""
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        self.assertIsNone(layer.lora_context)

        out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W8A8"))

        self.assertEqual(out.hidden_states.dtype, torch.int8)
        self.assertIsNotNone(out.pertoken_scale)

    @patch.dict(os.environ, {PREQUANT_ENV: "1"})
    def test_compatibility_device_keeps_bf16(self):
        """310P-style dispatchers read no prepare-stage scale, so stay bf16."""
        hidden_states, router_logits = self._inputs()
        layer = self._make_layer()
        with patch.object(self.prepare_finalize, "_device_supports_prequant", return_value=False):
            out = layer.prepare(hidden_states, router_logits, quant_type=FakeQuantType("W8A8"))

        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)

    # -- EP-SP path: veto falls back to bf16 --------------------------------

    def _ep_layer(self):
        self.moe_config.dp_size = 1
        self.moe_config.pcp_size = 1
        return self.prepare_finalize.PrepareAndFinalizeWithAllGather(self.moe_config)

    @contextlib.contextmanager
    def _fake_torch_ops(self):
        """``torch.ops.vllm`` is NPU-registered; stub it for the EP path."""
        fake_ops = MagicMock()
        fake_ops.maybe_all_gather_and_maybe_unpad.side_effect = lambda tensor: tensor
        with patch.object(self.prepare_finalize.torch.ops, "vllm", fake_ops, create=True):
            yield

    def test_ep_router_weight_veto_falls_back_to_bf16(self):
        """Every quantized EP scheme stays bf16 when the caller vetoes."""
        hidden_states, router_logits = self._inputs()
        layer = self._ep_layer()
        for quant_type in (
            QuantType.W8A8,
            QuantType.W4A8,
            QuantType.W8A8MXFP,
            QuantType.W4A8MXFP,
            QuantType.W4A4MXFP,
        ):
            with (
                self.subTest(quant_type=quant_type),
                patch.object(self.prepare_finalize.logger, "warning_once") as warn,
                self._fake_torch_ops(),
            ):
                out = layer._prepare_with_ep_group(
                    hidden_states,
                    router_logits,
                    quant_type=quant_type,
                    allow_prequant=False,
                )
                self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
                self.assertIsNone(out.pertoken_scale)
                warn.assert_called_once()

    def test_ep_prequant_unknown_flag_is_conservative(self):
        """A layer without the attribute resolves to allow_prequant=False."""
        hidden_states, router_logits = self._inputs()
        layer = self._ep_layer()
        allow_prequant = prequant_allowed_by_source(SimpleNamespace(), unknown=False)
        self.assertFalse(allow_prequant)
        with self._fake_torch_ops():
            out = layer._prepare_with_ep_group(
                hidden_states,
                router_logits,
                quant_type=QuantType.W8A8,
                allow_prequant=allow_prequant,
            )
        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)

    def test_ep_prequant_with_allow_true_quantizes(self):
        """allow_prequant=True keeps the int8 EP behavior."""
        hidden_states, router_logits = self._inputs()
        layer = self._ep_layer()
        with self._fake_torch_ops():
            out = layer._prepare_with_ep_group(
                hidden_states,
                router_logits,
                quant_type=QuantType.W8A8,
                allow_prequant=True,
            )
        self.assertEqual(out.hidden_states.dtype, torch.int8)
        self.assertIsNotNone(out.pertoken_scale)

    def test_ep_w4a8_uses_the_same_int8_payload_as_w8a8(self):
        """W4A8 shares the INT8 activation branch, so the guard covers it."""
        hidden_states, router_logits = self._inputs()
        layer = self._ep_layer()
        with self._fake_torch_ops():
            out = layer._prepare_with_ep_group(
                hidden_states,
                router_logits,
                quant_type=QuantType.W4A8,
                allow_prequant=True,
            )
        self.assertEqual(out.hidden_states.dtype, torch.int8)
        self.assertIsNotNone(out.pertoken_scale)
        self.assertEqual(out.pertoken_scale.shape[0], hidden_states.shape[0])

    def test_ep_unquantized_scheme_is_not_blocked(self):
        """Schemes that are not quantized in the EP path stay unaffected."""
        hidden_states, router_logits = self._inputs()
        layer = self._ep_layer()
        with self._fake_torch_ops():
            out = layer._prepare_with_ep_group(
                hidden_states,
                router_logits,
                quant_type=QuantType.NONE,
                allow_prequant=False,
            )
        self.assertEqual(out.hidden_states.dtype, torch.bfloat16)
        self.assertIsNone(out.pertoken_scale)


if __name__ == "__main__":
    unittest.main()
